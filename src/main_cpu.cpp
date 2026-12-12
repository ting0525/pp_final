#include "sgm_cpu.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <exception>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

constexpr char usage[] =
    "Usage: sgm_cpu --left <path> --right <path> --D <int> [--paths 8|4] "
    "[--version v0|v4] [--threads <int>] [--iters <int>] [--verify] "
    "[--gt <path>] [--gt-scale <float>] [--save-disp <png>]\n";

struct Options {
    std::filesystem::path left, right, gt, save_disp;
    SgmParams params;
    std::string_view version = "v0";
    int threads = 0;
    int iters = 1;
    bool verify = false;
    float gt_scale = 4.0f;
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
        if (i + 1 >= argc || std::string_view(argv[i + 1]).empty() ||
            std::string_view(argv[i + 1]).substr(0, 2) == "--") {
            throw std::invalid_argument("Missing value for " + std::string(option));
        }
        const char* value = argv[++i];
        if (option == "--left") {
            options.left = value;
        } else if (option == "--right") {
            options.right = value;
        } else if (option == "--D") {
            options.params.D = parse_int(value, option);
            have_D = true;
        } else if (option == "--paths") {
            options.params.num_paths = parse_int(value, option);
        } else if (option == "--version") {
            options.version = value;
        } else if (option == "--threads") {
            options.threads = parse_int(value, option);
        } else if (option == "--iters") {
            options.iters = parse_int(value, option);
        } else if (option == "--gt") {
            options.gt = value;
        } else if (option == "--gt-scale") {
            std::size_t parsed = 0;
            options.gt_scale = std::stof(value, &parsed);
            if (value[parsed] != '\0' || !std::isfinite(options.gt_scale) || options.gt_scale <= 0.0f) {
                throw std::invalid_argument("--gt-scale must be finite and positive");
            }
        } else if (option == "--save-disp") {
            options.save_disp = value;
        } else {
            throw std::invalid_argument("Unknown option " + std::string(option));
        }
    }
    if (options.left.empty() || options.right.empty() || !have_D) {
        throw std::invalid_argument("--left, --right, and --D are required");
    }
    if (options.params.D <= 0 || options.params.D - 1 > std::numeric_limits<std::int16_t>::max()) {
        throw std::invalid_argument("--D must be between 1 and 32768");
    }
    if (options.params.num_paths != 4 && options.params.num_paths != 8) {
        throw std::invalid_argument("--paths must be 4 or 8");
    }
    if (options.version != "v0" && options.version != "v4") {
        throw std::invalid_argument("--version must be v0 or v4");
    }
    if (options.threads < 0 || options.iters <= 0) {
        throw std::invalid_argument("--threads must be nonnegative and --iters must be positive");
    }
    return options;
}

StageTimings benchmark(const GrayImage& left, const GrayImage& right, const Options& options,
                       SgmOutputs& out) {
    constexpr double StageTimings::* fields[] = {
        &StageTimings::census_ms, &StageTimings::cost_ms, &StageTimings::agg_horiz_ms,
        &StageTimings::agg_vert_diag_ms, &StageTimings::agg_total_ms, &StageTimings::wta_lr_ms,
        &StageTimings::total_ms
    };
    StageTimings mean, sample;
    for (int i = 0; i < options.iters; ++i) {
        if (options.version == "v4") {
            sgm_v4_cpu(left, right, options.params, out, &sample, options.threads);
        } else {
            sgm_v0_cpu(left, right, options.params, out, &sample);
        }
        for (const auto field : fields) {
            mean.*field += sample.*field;
        }
    }
    for (const auto field : fields) {
        mean.*field /= options.iters;
    }
    mean.cpu_threads = sample.cpu_threads;
    return mean;
}

bool verify_outputs(const SgmOutputs& ref, const SgmOutputs& got) {
    bool exact = true;
    auto compare = [&](std::string_view label, const auto& expected, const auto& actual) {
        const auto diff = diff_vectors(expected, actual);
        std::cout << "diff_" << label << '=' << diff.count << '\n';
        if (diff.count != 0) {
            exact = false;
            std::cout << label << "_first_diff_idx=" << diff.first_idx << '\n'
                      << label << "_first_ref=" << diff.first_ref << '\n'
                      << label << "_first_v4=" << diff.first_got << '\n';
        }
    };
    compare("censusL", ref.censusL, got.censusL);
    compare("censusR", ref.censusR, got.censusR);
    compare("cost", ref.cost, got.cost);
    compare("S", ref.S, got.S);
    compare("dispL", ref.dispL, got.dispL);
    compare("dispR", ref.dispR, got.dispR);
    compare("dispLR", ref.dispLR, got.dispLR);
    return exact;
}

void print_timings(const StageTimings& timings) {
    std::cout << std::fixed << std::setprecision(3)
              << "census_ms=" << timings.census_ms << '\n'
              << "cost_ms=" << timings.cost_ms << '\n'
              << "agg_horiz_ms=" << timings.agg_horiz_ms << '\n'
              << "agg_vert_diag_ms=" << timings.agg_vert_diag_ms << '\n'
              << "agg_total_ms=" << timings.agg_total_ms << '\n'
              << "wta_lr_ms=" << timings.wta_lr_ms << '\n'
              << "total_ms=" << timings.total_ms << '\n';
}

void print_metrics(const EvalMetrics& metrics) {
    std::cout << std::fixed << std::setprecision(2)
              << "valid_gt=" << metrics.valid_gt << '\n'
              << "bad2_wta=" << metrics.bad2_wta << " (" << metrics.bad2_wta_pct << "%)\n"
              << "lr_kept=" << metrics.lr_kept << " (" << metrics.lr_kept_pct << "%)\n"
              << "valid_gt_lr_kept=" << metrics.valid_gt_lr_kept << '\n'
              << "bad2_lr=" << metrics.bad2_lr << " (" << metrics.bad2_lr_pct << "%)\n";
}

GrayImage visualize_disparity(int width, int height, const SgmOutputs& out, int D) {
    GrayImage image{width, height, std::vector<std::uint8_t>(out.dispLR.size(), 0)};
    const int max_disp = std::max(1, D - 1);
    for (std::size_t i = 0; i < out.dispLR.size(); ++i) {
        const int d = out.dispLR[i];
        if (d >= 0) {
            image.data[i] = static_cast<std::uint8_t>((255 * d + max_disp / 2) / max_disp);
        }
    }
    return image;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::cout << usage;
        return 0;
    }
    Options options;
    try {
        options = parse_options(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "sgm_cpu: " << error.what() << '\n' << usage;
        return 1;
    }

    try {
        const auto left = load_gray(options.left);
        const auto right = load_gray(options.right);
        SgmOutputs output;
        const auto timings = benchmark(left, right, options, output);
        const bool v4 = options.version == "v4";
        const bool avx512 = v4 && sgm_v4_uses_avx512(options.params);
        std::cout << "version=" << options.version << '\n'
                  << "simd=" << (avx512 ? "avx512" : "scalar") << '\n'
                  << "threads=" << timings.cpu_threads << '\n'
                  << "iters=" << options.iters << '\n'
                  << "timing_stat=mean\n"
                  << "width=" << left.width << " height=" << left.height
                  << " D=" << options.params.D << " paths=" << options.params.num_paths << '\n'
                  << "max(C)=" << static_cast<int>(*std::max_element(output.cost.begin(), output.cost.end()))
                  << " max(S)=" << *std::max_element(output.S.begin(), output.S.end()) << '\n';
        print_timings(timings);

        if (v4 && options.verify) {
            SgmOutputs reference;
            sgm_v0_cpu(left, right, options.params, reference);
            if (!verify_outputs(reference, output)) {
                return 1;
            }
        }
        if (!options.gt.empty()) {
            const auto gt = load_ground_truth(options.gt, options.gt_scale);
            if (gt.width != left.width || gt.height != left.height) {
                throw std::invalid_argument("Ground truth dimensions must match the stereo images");
            }
            print_metrics(evaluate_disparity(output.dispL, output.dispLR, gt));
        }
        if (!options.save_disp.empty()) {
            write_png_gray(options.save_disp, visualize_disparity(left.width, left.height, output, options.params.D));
        }
    } catch (const std::exception& error) {
        std::cerr << "sgm_cpu: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
