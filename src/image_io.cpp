#include "image_io.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <fstream>
#include <limits>
#include <locale>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "PFM requires 32-bit IEEE 754 floats");

std::size_t pixel_count(int width, int height) {
    if (width <= 0 || height <= 0 ||
        static_cast<std::size_t>(width) > std::numeric_limits<std::size_t>::max() / height) {
        throw std::invalid_argument("Invalid image dimensions");
    }
    return static_cast<std::size_t>(width) * height;
}

bool valid_disparity(float value) {
    return std::isfinite(value) && value > 0.0f;
}

bool little_endian() {
    const std::uint32_t one = 1;
    return *reinterpret_cast<const unsigned char*>(&one) == 1;
}

std::string pfm_header_line(std::istream& input) {
    std::string line;
    while (std::getline(input, line)) {
        const auto comment = line.find('#');
        if (comment != std::string::npos) {
            line.erase(comment);
        }
        const auto first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos) {
            return line.substr(first, line.find_last_not_of(" \t\r") - first + 1);
        }
    }
    throw std::runtime_error("Incomplete PFM header");
}

double percentage(std::size_t numerator, std::size_t denominator) {
    return denominator == 0 ? 0.0 : 100.0 * numerator / denominator;
}

}  // namespace

GrayImage load_gray(const std::filesystem::path& path) {
    GrayImage image;
    const auto filename = path.string();
    std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> pixels(
        stbi_load(filename.c_str(), &image.width, &image.height, nullptr, 1), stbi_image_free);
    if (!pixels) {
        throw std::runtime_error("Cannot load image " + filename + ": " + stbi_failure_reason());
    }
    image.data.assign(pixels.get(), pixels.get() + pixel_count(image.width, image.height));
    return image;
}

FloatImage load_pfm(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("Cannot open PFM " + path.string());
    }
    if (pfm_header_line(input) != "Pf") {
        throw std::runtime_error("Expected a grayscale Pf image in " + path.string());
    }

    FloatImage image;
    std::istringstream dimensions(pfm_header_line(input));
    std::istringstream scale_line(pfm_header_line(input));
    scale_line.imbue(std::locale::classic());
    float scale = 0.0f;
    std::string extra;
    if (!(dimensions >> image.width >> image.height) || (dimensions >> extra) ||
        !(scale_line >> scale) || (scale_line >> extra) || !std::isfinite(scale) || scale == 0.0f) {
        throw std::runtime_error("Invalid PFM header in " + path.string());
    }

    const bool swap_bytes = (scale < 0.0f) != little_endian();
    image.data.resize(pixel_count(image.width, image.height));
    const auto row_bytes = static_cast<std::streamsize>(static_cast<std::size_t>(image.width) * sizeof(float));
    for (int y = image.height - 1; y >= 0; --y) {
        float* row = image.data.data() + static_cast<std::size_t>(y) * image.width;
        if (!input.read(reinterpret_cast<char*>(row), row_bytes)) {
            throw std::runtime_error("Truncated PFM raster in " + path.string());
        }
        for (int x = 0; x < image.width; ++x) {
            if (swap_bytes) {
                auto* bytes = reinterpret_cast<unsigned char*>(&row[x]);
                std::reverse(bytes, bytes + sizeof(float));
            }
            if (!valid_disparity(row[x])) {
                row[x] = std::numeric_limits<float>::infinity();
            }
        }
    }
    return image;
}

FloatImage load_ground_truth(const std::filesystem::path& path, float png_scale) {
    auto extension = path.extension().string();
    for (char& ch : extension) {
        ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    if (extension == ".pfm") {
        return load_pfm(path);
    }
    if (extension != ".png") {
        throw std::invalid_argument("Ground truth must be a PFM or PNG image");
    }
    if (!valid_disparity(png_scale)) {
        throw std::invalid_argument("PNG ground truth scale must be finite and positive");
    }

    FloatImage image;
    const auto filename = path.string();
    if (stbi_is_16_bit(filename.c_str())) {
        std::unique_ptr<stbi_us, decltype(&stbi_image_free)> pixels(
            stbi_load_16(filename.c_str(), &image.width, &image.height, nullptr, 1), stbi_image_free);
        if (!pixels) {
            throw std::runtime_error("Cannot load ground truth " + filename + ": " + stbi_failure_reason());
        }
        image.data.assign(pixels.get(), pixels.get() + pixel_count(image.width, image.height));
    } else {
        const GrayImage gray = load_gray(path);
        image.width = gray.width;
        image.height = gray.height;
        image.data.assign(gray.data.begin(), gray.data.end());
    }
    for (float& value : image.data) {
        value = value > 0.0f ? value / png_scale : std::numeric_limits<float>::infinity();
    }
    return image;
}

void write_pfm(const std::filesystem::path& path, const FloatImage& image) {
    if (image.data.size() != pixel_count(image.width, image.height)) {
        throw std::invalid_argument("PFM data size does not match image dimensions");
    }
    std::ofstream output(path, std::ios::binary);
    if (!output) {
        throw std::runtime_error("Cannot open PFM for writing: " + path.string());
    }
    output.imbue(std::locale::classic());
    output << "Pf\n" << image.width << ' ' << image.height << '\n'
           << (little_endian() ? "-1.0\n" : "1.0\n");
    const auto row_bytes = static_cast<std::streamsize>(static_cast<std::size_t>(image.width) * sizeof(float));
    for (int y = image.height - 1; y >= 0; --y) {
        const float* row = image.data.data() + static_cast<std::size_t>(y) * image.width;
        output.write(reinterpret_cast<const char*>(row), row_bytes);
    }
    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write PFM " + path.string());
    }
}

void write_png_gray(const std::filesystem::path& path, const GrayImage& image) {
    if (image.data.size() != pixel_count(image.width, image.height)) {
        throw std::invalid_argument("PNG data size does not match image dimensions");
    }
    if (!stbi_write_png(path.string().c_str(), image.width, image.height, 1,
                        image.data.data(), image.width)) {
        throw std::runtime_error("Cannot write PNG " + path.string());
    }
}

EvalMetrics evaluate_disparity(const std::vector<std::int16_t>& dispL,
                               const std::vector<std::int16_t>& dispLR,
                               const FloatImage& gt, float thresh) {
    if (gt.data.size() != pixel_count(gt.width, gt.height) ||
        dispL.size() != gt.data.size() || dispLR.size() != gt.data.size()) {
        throw std::invalid_argument("Disparity and ground truth dimensions must match");
    }
    if (!std::isfinite(thresh) || thresh < 0.0f) {
        throw std::invalid_argument("Disparity error threshold must be finite and nonnegative");
    }

    EvalMetrics result;
    for (std::size_t i = 0; i < gt.data.size(); ++i) {
        const bool kept = dispLR[i] >= 0;
        result.lr_kept += kept;
        const float reference = gt.data[i];
        if (valid_disparity(reference)) {
            ++result.valid_gt;
            result.bad2_wta += dispL[i] < 0 || std::abs(dispL[i] - reference) > thresh;
            if (kept) {
                ++result.valid_gt_lr_kept;
                result.bad2_lr += std::abs(dispLR[i] - reference) > thresh;
            }
        }
    }
    result.bad2_wta_pct = percentage(result.bad2_wta, result.valid_gt);
    result.lr_kept_pct = percentage(result.lr_kept, gt.data.size());
    result.bad2_lr_pct = percentage(result.bad2_lr, result.valid_gt_lr_kept);
    return result;
}
