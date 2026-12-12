#!/usr/bin/env bash
#SBATCH -p nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --mem=12G
#SBATCH -t 00:05:00
#SBATCH -J sgm_m45_verify
#SBATCH -o results/m45_verify_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if ! type module >/dev/null 2>&1 || ! module load cuda; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

if [[ ! -f data/motorcycle_half/im0.png || ! -f data/motorcycle_half/im1.png ]]; then
    make make_half
    ./build/make_half data/motorcycle_full data/motorcycle_half
fi

nvidia-smi

verify() {
    local scene="$1" left="$2" right="$3" disparities="$4" version
    for version in v2c v3c; do
        echo "verify dataset=$scene version=$version D=$disparities"
        ./build/sgm_gpu --version "$version" --left "data/$scene/$left" \
            --right "data/$scene/$right" --D "$disparities" --warmup 0 --iters 1 --verify
    done
}

verify cones im2.png im6.png 64
verify teddy im2.png im6.png 64
verify motorcycle_half im0.png im1.png 128
verify motorcycle_full im0.png im1.png 256

benchmark() {
    local scene="$1" left="$2" right="$3" disparities="$4" version
    for version in v1b v2c v3c; do
        echo "benchmark dataset=$scene version=$version D=$disparities"
        ./build/sgm_gpu --version "$version" --left "data/$scene/$left" \
            --right "data/$scene/$right" --D "$disparities" --warmup 5 --iters 20
    done
}

benchmark cones im2.png im6.png 64
benchmark motorcycle_half im0.png im1.png 128
benchmark motorcycle_full im0.png im1.png 256

echo "=== LIBSGM BASELINE ==="
./build/bench_libsgm --left data/cones/im2.png --right data/cones/im6.png --D 64 --paths 8 --warmup 5 --iters 20 --gt data/cones/disp2.png --gt-scale 4
./build/bench_libsgm --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --paths 8 --warmup 5 --iters 20 --gt data/motorcycle_half/disp0.pfm
./build/bench_libsgm --left data/motorcycle_full/im0.png --right data/motorcycle_full/im1.png --D 256 --paths 8 --warmup 5 --iters 20 --gt data/motorcycle_full/disp0.pfm
./build/bench_libsgm --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --paths 4 --warmup 5 --iters 20 --gt data/motorcycle_half/disp0.pfm
