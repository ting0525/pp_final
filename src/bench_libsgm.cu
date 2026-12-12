#include "image_io.h"
#include "sgm_gpu.h"
#include "sgm_gpu_common.cuh"
#include "libsgm.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int parse_int(std::string_view text, std::string_view opt) {
    int val = 0;
    const char* end = text.data() + text.size();
    const auto r = std::from_chars(text.data(), end, val);
    if (r.ec != std::errc{} || r.ptr != end) {
        throw std::invalid_argument("Invalid integer for " + std::string(opt));
    }
    return val;
}

}  // namespace

int main(int argc, char* argv[]) {
    std::filesystem::path left_path, right_path, gt_path;
    int D = 128;
    int paths = 8;
    int warmup = 5;
    int iters = 20;
    float gt_scale = 4.0f;

    try {
        for (int i = 1; i < argc; ++i) {
            const std::string_view opt = argv[i];
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for " + std::string(opt));
            }
            const char* val = argv[++i];
            if (opt == "--left") left_path = val;
            else if (opt == "--right") right_path = val;
            else if (opt == "--D") D = parse_int(val, opt);
            else if (opt == "--paths") paths = parse_int(val, opt);
            else if (opt == "--warmup") warmup = parse_int(val, opt);
            else if (opt == "--iters") iters = parse_int(val, opt);
            else if (opt == "--gt") gt_path = val;
            else if (opt == "--gt-scale") gt_scale = std::stof(val);
            else throw std::invalid_argument("Unknown option " + std::string(opt));
        }
        if (left_path.empty() || right_path.empty()) {
            throw std::invalid_argument("Usage: bench_libsgm --left <p> --right <p> --D 64|128|256 [--paths 8|4] [--warmup 5] [--iters 20] [--gt <p>] [--gt-scale 4]");
        }

        const auto left = load_gray(left_path);
        const auto right = load_gray(right_path);
        if (left.width != right.width || left.height != right.height) {
            throw std::invalid_argument("Image dimension mismatch");
        }
        const int W = left.width;
        const int H = left.height;
        const std::size_t pixels = static_cast<std::size_t>(W) * H;
        const int out_bits = (D > 128) ? 16 : 8;

        size_t free_before = 0, total_mem = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_before, &total_mem));

        sgm_gpu_detail::DeviceBuffer<std::uint8_t> d_L(pixels), d_R(pixels);
        sgm_gpu_detail::DeviceBuffer<std::uint16_t> d_out(pixels);
        CUDA_CHECK(cudaMemcpy(d_L.data(), left.data.data(), pixels, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_R.data(), right.data.data(), pixels, cudaMemcpyHostToDevice));

        sgm::StereoSGM::Parameters param(
            10, 120, 0.95f, false,
            paths == 4 ? sgm::PathType::SCAN_4PATH : sgm::PathType::SCAN_8PATH,
            0, 1, sgm::CensusType::CENSUS_9x7);
        sgm::StereoSGM ssgm(W, H, D, 8, out_bits, sgm::EXECUTE_INOUT_CUDA2CUDA, param);

        size_t free_after = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_after, &total_mem));
        const size_t gpu_mem_used = (free_before > free_after) ? (free_before - free_after) : 0;

        for (int i = 0; i < warmup; ++i) {
            ssgm.execute(d_L.data(), d_R.data(), d_out.data());
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        sgm_gpu_detail::CudaEventTimer t0, t1;
        std::vector<double> samples;
        samples.reserve(iters);
        for (int i = 0; i < iters; ++i) {
            t0.record();
            ssgm.execute(d_L.data(), d_R.data(), d_out.data());
            t1.record();
            t1.synchronize();
            samples.push_back(t0.elapsed_ms(t1));
        }

        const auto stats = sgm_gpu_detail::compute_stats(samples);
        const double updates = static_cast<double>(W) * H * D * paths;
        const double g_updates = stats.median_ms > 0 ? updates / (stats.median_ms * 1e6) : 0.0;

        std::cout << std::fixed << std::setprecision(6)
                  << "version=libsgm\n"
                  << "width=" << W << "\n"
                  << "height=" << H << "\n"
                  << "D=" << D << "\n"
                  << "paths=" << paths << "\n"
                  << "warmup=" << warmup << "\n"
                  << "iters=" << iters << "\n"
                  << "gpu_mem_bytes=" << gpu_mem_used << "\n"
                  << "full_pipeline_median_ms=" << stats.median_ms << "\n"
                  << "full_pipeline_min_ms=" << stats.min_ms << "\n"
                  << "full_pipeline_max_ms=" << stats.max_ms << "\n"
                  << "pipeline_g_updates_per_s=" << g_updates << "\n";

        if (!gt_path.empty()) {
            const auto gt = load_ground_truth(gt_path, gt_scale);
            const int inv = ssgm.get_invalid_disparity();
            std::vector<std::int16_t> disp(pixels, -1);
            if (out_bits == 8) {
                std::vector<std::uint8_t> raw(pixels);
                CUDA_CHECK(cudaMemcpy(raw.data(), d_out.data(), pixels, cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < pixels; ++i) {
                    disp[i] = (static_cast<int>(raw[i]) == inv) ? -1 : static_cast<std::int16_t>(raw[i]);
                }
            } else {
                std::vector<std::uint16_t> raw(pixels);
                CUDA_CHECK(cudaMemcpy(raw.data(), d_out.data(), pixels * 2, cudaMemcpyDeviceToHost));
                for (std::size_t i = 0; i < pixels; ++i) {
                    disp[i] = (static_cast<int>(raw[i]) == inv) ? -1 : static_cast<std::int16_t>(raw[i]);
                }
            }
            const auto m = evaluate_disparity(disp, disp, gt);
            std::cout << "lr_kept_pct=" << m.lr_kept_pct << "\n"
                      << "bad2_lr_pct=" << m.bad2_lr_pct << "\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "bench_libsgm: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
