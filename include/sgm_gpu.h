#pragma once

#include "image_io.h"
#include "sgm_types.h"

#include <cuda_runtime.h>

#include <stdexcept>
#include <string>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        const cudaError_t cuda_check_error = (call);                            \
        if (cuda_check_error != cudaSuccess) {                                  \
            throw std::runtime_error(std::string(__FILE__) + ":" +               \
                                     std::to_string(__LINE__) + ": " + #call +  \
                                     ": " + cudaGetErrorString(cuda_check_error)); \
        }                                                                       \
    } while (false)

struct GpuBenchConfig {
    int warmup = 5;
    int iters = 20;
    int K = 8;
    int Wb = 32;
    bool compute_outputs = true;  // A non-null output also requires WTA and LR.
};

struct TimingStats {
    double median_ms = 0, min_ms = 0, max_ms = 0;
};

struct GpuBenchResult {
    StageTimings median_stages;
    TimingStats agg_horiz, agg_vert_diag, agg_total, full_pipeline;
    double empty_launch_us = 0;
    std::size_t gpu_mem_bytes = 0;
    std::size_t launch_count = 0;  // Vertical and diagonal cooperative launches per iteration.
};

double measure_empty_kernel_launch_us(int warmup = 100, int iters = 1000);

void sgm_v1a_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v1b_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v1c_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v2a_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v2b_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v2c_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v3_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
void sgm_v3c_gpu(const GrayImage& left, const GrayImage& right, const SgmParams& params,
                 SgmOutputs* out, const GpuBenchConfig& cfg, GpuBenchResult& res);
