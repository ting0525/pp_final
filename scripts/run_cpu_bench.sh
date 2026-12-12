#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

echo "=== CPU V4 VERIFY (0-DIFF vs V0) ==="
./build/sgm_cpu --version v4 --left data/cones/im2.png --right data/cones/im6.png --D 64 --threads 16 --verify
./build/sgm_cpu --version v4 --left data/teddy/im2.png --right data/teddy/im6.png --D 64 --threads 16 --verify
./build/sgm_cpu --version v4 --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --threads 32 --verify

echo "=== CPU V4 THREAD SCALING (motorcycle_half D=128) ==="
for t in 1 4 8 16 32 64; do
    echo "--- V4 threads=$t ---"
    ./build/sgm_cpu --version v4 --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --threads "$t" --iters 3
done

echo "=== CPU V4 ALL DATASETS (threads=32) ==="
echo "--- cones D=64 ---"
./build/sgm_cpu --version v4 --left data/cones/im2.png --right data/cones/im6.png --D 64 --threads 32 --iters 5
echo "--- motorcycle_half D=128 ---"
./build/sgm_cpu --version v4 --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --threads 32 --iters 5
echo "--- motorcycle_full D=256 ---"
./build/sgm_cpu --version v4 --left data/motorcycle_full/im0.png --right data/motorcycle_full/im1.png --D 256 --threads 32 --iters 3
