#include "image_io.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr << "Usage: png_to_u8 <left.png> <right.png> <D> <out_dir>\n";
        return 64;
    }
    const std::filesystem::path left_path = argv[1];
    const std::filesystem::path right_path = argv[2];
    const int D = std::atoi(argv[3]);
    const std::filesystem::path out_dir = argv[4];

    const GrayImage L = load_gray(left_path);
    const GrayImage R = load_gray(right_path);
    if (L.width != R.width || L.height != R.height) {
        std::cerr << "Error: left/right image dimensions mismatch\n";
        return 1;
    }
    std::filesystem::create_directories(out_dir);

    {
        std::ofstream f(out_dir / "left.u8", std::ios::binary);
        f.write(reinterpret_cast<const char*>(L.data.data()), static_cast<std::streamsize>(L.data.size()));
    }
    {
        std::ofstream f(out_dir / "right.u8", std::ios::binary);
        f.write(reinterpret_cast<const char*>(R.data.data()), static_cast<std::streamsize>(R.data.size()));
    }
    {
        std::ofstream f(out_dir / "meta.txt");
        f << L.width << " " << L.height << " " << D << " 10 120\n";
    }
    std::cout << "Prepared W-series dataset in " << out_dir << " ("
              << L.width << "x" << L.height << ", D=" << D << ")\n";
    return 0;
}
