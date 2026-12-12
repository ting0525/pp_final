#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <vector>

struct GrayImage {
    int width = 0, height = 0;
    std::vector<std::uint8_t> data;
};

struct FloatImage {
    int width = 0, height = 0;
    std::vector<float> data;
};

struct EvalMetrics {
    std::size_t valid_gt = 0, bad2_wta = 0;
    double bad2_wta_pct = 0;
    std::size_t lr_kept = 0;
    double lr_kept_pct = 0;
    std::size_t valid_gt_lr_kept = 0, bad2_lr = 0;
    double bad2_lr_pct = 0;
};

GrayImage load_gray(const std::filesystem::path& path);
FloatImage load_pfm(const std::filesystem::path& path);
FloatImage load_ground_truth(const std::filesystem::path& path, float png_scale = 4.0f);
void write_pfm(const std::filesystem::path& path, const FloatImage& image);
void write_png_gray(const std::filesystem::path& path, const GrayImage& image);

// LR coverage uses all pixels. Each error rate uses the valid GT pixels in its evaluated set.
EvalMetrics evaluate_disparity(const std::vector<std::int16_t>& dispL,
                               const std::vector<std::int16_t>& dispLR,
                               const FloatImage& gt, float thresh = 2.0f);
