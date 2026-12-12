#include "sgm_cpu.h"
#include "sgm_gpu.h"

#include <charconv>
#include <cmath>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <system_error>

namespace {

constexpr char usage[] =
    "Usage: sgm_gpu --version v1a|v1b|v1c|v2a|v2b|v2c|v3|v3c --left <path> --right <path> --D 64|128|256 "
    "[--paths 8|4] [--K 8] [--Wb 32] [--warmup 5] [--iters 20] [--verify] "
    "[--gt <path>] [--gt-scale <float>] [--empty-launch]\n"
    "       v2a forces K=1. v2a, v2b, v2c, v3, and v3c require --paths 8.\n"
    "       sgm_gpu --empty-launch\n";

struct Options {
    std::string_view version;
    std::filesystem::path left, right, gt;
    SgmParams params;
    GpuBenchConfig bench;
    float gt_scale = 4.0f;
    bool verify = false;
    bool empty_launch = false;

    bool uses_tiled_sweep() const { return version == "v2a" || version == "v2b" || version == "v3"; }
    bool uses_cooperative_sweep() const { return version == "v2c" || version == "v3c"; }
};

int parse_int(std::string_view text, std::string_view option) {
    int value = 0;
    const char* end = text.data() + text.size();
    const auto parsed = std::from_chars(text.data(), end, value);
    if (parsed.ec != std::errc{} || parsed.ptr != end) {
        throw std::invalid_argument("Invalid integer for " + std::string(option));
    }
    return value;
}

Options parse_options(int argc, char* argv[]) {
    Options options;
    bool have_D = false;
    for (int i = 1; i < argc; ++i) {
        const std::string_view option = argv[i];
        if (option == "--verify") {
            options.verify = true;
            continue;
        }
        if (option == "--empty-launch") {
            options.empty_launch = true;
            continue;
        }
        if (i + 1 >= argc || std::string_view(argv[i + 1]).empty() ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::invalid_argument("Missing value for " + std::string(option));
        }
        const char* value = argv[++i];
        if (option == "--version") {
            options.version = value;
        } else if (option == "--left") {
            options.left = value;
        } else if (option == "--right") {
            options.right = value;
        } else if (option == "--D") {
            options.params.D = parse_int(value, option);
            have_D = true;
        } else if (option == "--paths") {
            options.params.num_paths = parse_int(value, option);
        } else if (option == "--K") {
            options.bench.K = parse_int(value, option);
        } else if (option == "--Wb") {
            options.bench.Wb = parse_int(value, option);
        } else if (option == "--warmup") {
            options.bench.warmup = parse_int(value, option);
        } else if (option == "--iters") {
            options.bench.iters = parse_int(value, option);
        } else if (option == "--gt") {
            options.gt = value;
        } else if (option == "--gt-scale") {
            std::size_t parsed = 0;
            options.gt_scale = std::stof(value, &parsed);
            if (value[parsed] != '\0' || !std::isfinite(options.gt_scale) || options.gt_scale <= 0) {
                throw std::invalid_argument("--gt-scale must be finite and positive");
            }
        } else {
            throw std::invalid_argument("Unknown option " + std::string(option));
        }
    }
    if (options.version.empty() || options.left.empty() || options.right.empty() || !have_D) {
        throw std::invalid_argument("--version, --left, --right, and --D are required");
    }
    if (options.version != "v1a" && options.version != "v1b" && options.version != "v1c" &&
        !options.uses_tiled_sweep() && !options.uses_cooperative_sweep()) {
        throw std::invalid_argument("--version must be v1a, v1b, v1c, v2a, v2b, v2c, v3, or v3c");
    }
    if (options.params.D != 64 && options.params.D != 128 && options.params.D != 256) {
        throw std::invalid_argument("--D must be 64, 128, or 256");
    }
    if (options.params.num_paths != 4 && options.params.num_paths != 8) {
        throw std::invalid_argument("--paths must be 4 or 8");
    }
    if (options.uses_tiled_sweep()) {
        const std::string gpu = options.version == "v3" ? "GPU V3" : "GPU V2";
        if (options.params.num_paths != 8) {
            throw std::invalid_argument(gpu + " requires --paths 8");
        }
        if (options.version == "v2a") {
            options.bench.K = 1;
        }
        if (options.bench.K <= 0 || options.bench.Wb <= 0) {
            throw std::invalid_argument("--K and --Wb must be positive for " + gpu);
        }
    }
    if (options.uses_cooperative_sweep() && options.params.num_paths != 8) {
        throw std::invalid_argument("GPU cooperative sweep requires --paths 8");
    }
    if (options.bench.warmup < 0 || options.bench.iters <= 0) {
        throw std::invalid_argument("--warmup must be nonnegative and --iters must be positive");
    }
    return options;
}

void print_stats(std::string_view key, const TimingStats& stats) {
    std::cout << key << "_median_ms=" << stats.median_ms << '\n'
              << key << "_min_ms=" << stats.min_ms << '\n'
              << key << "_max_ms=" << stats.max_ms << '\n';
}

void print_benchmark(const GrayImage& image, const Options& options, const GpuBenchResult& result) {
    const auto& times = result.median_stages;
    const double updates = static_cast<double>(image.width) * image.height *
                           options.params.D * options.params.num_paths;
    const double throughput = times.agg_total_ms > 0 ? updates / (times.agg_total_ms * 1e6) : 0;
    std::cout << std::fixed << std::setprecision(6)
              << "version=" << options.version << '\n'
              << "width=" << image.width << '\n'
              << "height=" << image.height << '\n'
              << "D=" << options.params.D << '\n'
              << "paths=" << options.params.num_paths << '\n'
              << "warmup=" << options.bench.warmup << '\n'
              << "iters=" << options.bench.iters << '\n'
              << "gpu_mem_bytes=" << result.gpu_mem_bytes << '\n'
              << "h2d_ms=" << times.h2d_ms << '\n'
              << "census_ms=" << times.census_ms << '\n'
              << "cost_ms=" << times.cost_ms << '\n'
              << "wta_lr_ms=" << times.wta_lr_ms << '\n'
              << "d2h_ms=" << times.d2h_ms << '\n'
              << "total_ms=" << times.total_ms << '\n'
              << "throughput_g_updates_per_s=" << throughput << '\n';
    if (options.uses_tiled_sweep()) {
        const auto batches = static_cast<std::size_t>((image.height - 1) / options.bench.K + 1);
        std::cout << "K=" << options.bench.K << '\n'
                  << "Wb=" << options.bench.Wb << '\n'
                  << "launch_count=" << 2 * batches << '\n';
    } else if (options.uses_cooperative_sweep()) {
        std::cout << "launch_count=" << result.launch_count << '\n';
    }
    print_stats("agg_horiz", result.agg_horiz);
    print_stats("agg_vert_diag", result.agg_vert_diag);
    print_stats("agg_total", result.agg_total);
    print_stats("full_pipeline", result.full_pipeline);
    if (options.empty_launch) {
        std::cout << "empty_launch_us=" << result.empty_launch_us << '\n';
    }
}

void print_metrics(const EvalMetrics& metrics) {
    std::cout << "valid_gt=" << metrics.valid_gt << '\n'
              << "bad2_wta=" << metrics.bad2_wta << '\n'
              << "bad2_wta_pct=" << metrics.bad2_wta_pct << '\n'
              << "lr_kept=" << metrics.lr_kept << '\n'
              << "lr_kept_pct=" << metrics.lr_kept_pct << '\n'
              << "valid_gt_lr_kept=" << metrics.valid_gt_lr_kept << '\n'
              << "bad2_lr=" << metrics.bad2_lr << '\n'
              << "bad2_lr_pct=" << metrics.bad2_lr_pct << '\n';
}

bool verify_outputs(const SgmOutputs& ref, const SgmOutputs& got, const Options& options) {
    bool exact = true;
    auto compare = [&](std::string_view label, const auto& expected, const auto& actual) {
        const auto diff = diff_vectors(expected, actual);
        std::cout << "diff_" << label << '=' << diff.count << '\n';
        if (diff.count != 0) {
            exact = false;
            std::cout << label << "_first_diff_idx=" << diff.first_idx << '\n'
                      << label << "_first_ref=" << diff.first_ref << '\n'
                      << label << "_first_gpu=" << diff.first_got << '\n';
        }
    };
    compare("censusL", ref.censusL, got.censusL);
    compare("censusR", ref.censusR, got.censusR);
    if (options.version == "v1c" || options.version == "v3" || options.version == "v3c") {
        std::cout << "diff_cost=skipped\n";
    } else {
        compare("cost", ref.cost, got.cost);
    }
    compare("S", ref.S, got.S);
    compare("dispL", ref.dispL, got.dispL);
    compare("dispR", ref.dispR, got.dispR);
    compare("dispLR", ref.dispLR, got.dispLR);
    return exact;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    if (argc == 2 && std::string_view(argv[1]) == "--empty-launch") {
        try {
            const double us = measure_empty_kernel_launch_us();
            std::cout << std::fixed << std::setprecision(6) << "empty_launch_us=" << us << '\n';
            return 0;
        } catch (const std::exception& error) {
            std::cerr << "sgm_gpu: " << error.what() << '\n';
            return 1;
        }
    }
    Options options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "sgm_gpu: " << error.what() << '\n' << usage;
        return 1;
    }

    try {
        const auto left = load_gray(options.left);
        const auto right = load_gray(options.right);
        SgmOutputs output;
        GpuBenchResult result;
        auto run = sgm_v1b_gpu;
        if (options.version == "v1a") {
            run = sgm_v1a_gpu;
        } else if (options.version == "v1c") {
            run = sgm_v1c_gpu;
        } else if (options.version == "v2a") {
            run = sgm_v2a_gpu;
        } else if (options.version == "v2b") {
            run = sgm_v2b_gpu;
        } else if (options.version == "v2c") {
            run = sgm_v2c_gpu;
        } else if (options.version == "v3") {
            run = sgm_v3_gpu;
        } else if (options.version == "v3c") {
            run = sgm_v3c_gpu;
        }
        run(left, right, options.params, options.verify || !options.gt.empty() ? &output : nullptr,
            options.bench, result);
        if (options.empty_launch) {
            result.empty_launch_us = measure_empty_kernel_launch_us();
        }
        print_benchmark(left, options, result);
        bool exact = true;
        if (options.verify) {
            SgmOutputs reference;
            sgm_v0_cpu(left, right, options.params, reference);
            exact = verify_outputs(reference, output, options);
        }
        if (!options.gt.empty()) {
            const auto gt = load_ground_truth(options.gt, options.gt_scale);
            if (gt.width != left.width || gt.height != left.height) {
                throw std::invalid_argument("Ground truth dimensions must match the stereo images");
            }
            print_metrics(evaluate_disparity(output.dispL, output.dispLR, gt));
        }
        return exact ? 0 : 1;
    } catch (const std::exception& error) {
        std::cerr << "sgm_gpu: " << error.what() << '\n';
        return 1;
    }
}
