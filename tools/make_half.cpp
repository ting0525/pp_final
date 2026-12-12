#include "image_io.h"

#include <cmath>
#include <exception>
#include <filesystem>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

GrayImage downsample_gray(const GrayImage& input) {
    GrayImage half;
    half.width = input.width / 2;
    half.height = input.height / 2;
    half.data.resize(static_cast<std::size_t>(half.width) * half.height);
    for (int y = 0; y < half.height; ++y) {
        for (int x = 0; x < half.width; ++x) {
            const std::size_t top = static_cast<std::size_t>(2 * y) * input.width + 2 * x;
            const std::size_t bottom = top + input.width;
            const int sum = input.data[top] + input.data[top + 1] +
                            input.data[bottom] + input.data[bottom + 1];
            half.data[static_cast<std::size_t>(y) * half.width + x] =
                static_cast<std::uint8_t>((sum + 2) / 4);
        }
    }
    return half;
}

FloatImage downsample_disparity(const FloatImage& input) {
    FloatImage half;
    half.width = input.width / 2;
    half.height = input.height / 2;
    half.data.resize(static_cast<std::size_t>(half.width) * half.height);
    for (int y = 0; y < half.height; ++y) {
        for (int x = 0; x < half.width; ++x) {
            double sum = 0.0;
            int valid = 0;
            for (int dy = 0; dy < 2; ++dy) {
                const std::size_t row = static_cast<std::size_t>(2 * y + dy) * input.width;
                for (int dx = 0; dx < 2; ++dx) {
                    const float value = input.data[row + 2 * x + dx];
                    if (std::isfinite(value) && value > 0.0f) {
                        sum += value;
                        ++valid;
                    }
                }
            }
            half.data[static_cast<std::size_t>(y) * half.width + x] =
                valid == 0 ? std::numeric_limits<float>::infinity() : static_cast<float>(sum / (2.0 * valid));
        }
    }
    return half;
}

}  // namespace

int main(int argc, char* argv[]) {
    if (argc != 3) {
        std::cerr << "Usage: make_half <full_dir> <half_dir>\n";
        return 1;
    }
    try {
        const std::filesystem::path full_dir = argv[1];
        const std::filesystem::path half_dir = argv[2];
        const auto left = load_gray(full_dir / "im0.png");
        const auto right = load_gray(full_dir / "im1.png");
        const auto gt = load_pfm(full_dir / "disp0.pfm");
        if (left.width < 2 || left.height < 2 || left.width != right.width || left.height != right.height ||
            left.width != gt.width || left.height != gt.height) {
            throw std::invalid_argument("Inputs must have matching dimensions of at least 2x2");
        }
        const auto half_left = downsample_gray(left);
        const auto half_right = downsample_gray(right);
        const auto half_gt = downsample_disparity(gt);
        std::filesystem::create_directories(half_dir);
        write_png_gray(half_dir / "im0.png", half_left);
        write_png_gray(half_dir / "im1.png", half_right);
        write_pfm(half_dir / "disp0.pfm", half_gt);
        std::cout << "Wrote " << half_left.width << 'x' << half_left.height << " images and disparity to "
                  << half_dir << '\n';
    } catch (const std::exception& error) {
        std::cerr << "make_half: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
