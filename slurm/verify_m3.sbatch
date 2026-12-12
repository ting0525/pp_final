#!/usr/bin/env bash
#SBATCH -p nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --mem=12G
#SBATCH -t 00:05:00
#SBATCH -J sgm_m3_verify
#SBATCH -o results/m3_verify_%j.out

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
    local version="$1" scene="$2" left="$3" right="$4" disparities="$5" k="$6" wb="$7"
    echo "dataset=$scene version=$version K=$k Wb=$wb"
    ./build/sgm_gpu --version "$version" --left "data/$scene/$left" \
        --right "data/$scene/$right" --D "$disparities" --K "$k" --Wb "$wb" \
        --warmup 0 --iters 1 --verify
}

verify_scene() {
    verify v2a "$@" 1 32
    verify v2b "$@" 2 16
    verify v2b "$@" 4 32
    verify v2b "$@" 8 32
    verify v2b "$@" 16 32
    verify v2b "$@" 8 16
    verify v2b "$@" 8 64
}

verify_scene cones im2.png im6.png 64
verify_scene teddy im2.png im6.png 64
verify_scene motorcycle_half im0.png im1.png 128
verify v2b motorcycle_full im0.png im1.png 256 8 32

echo "=== M3 QUICK BENCHMARK PREVIEW (motorcycle_half D=128) ==="
./build/sgm_gpu --version v1b --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --warmup 5 --iters 20
for wb in 4 8 16 32; do
    ./build/sgm_gpu --version v2a --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --Wb "$wb" --warmup 5 --iters 20
done
for k in 2 4 8 16; do
    for wb in 8 16 32 64; do
        ./build/sgm_gpu --version v2b --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --K "$k" --Wb "$wb" --warmup 5 --iters 20
    done
done

echo "=== M3 QUICK BENCHMARK PREVIEW (motorcycle_full D=256) ==="
./build/sgm_gpu --version v1b --left data/motorcycle_full/im0.png --right data/motorcycle_full/im1.png --D 256 --warmup 5 --iters 20
./build/sgm_gpu --version v2a --left data/motorcycle_full/im0.png --right data/motorcycle_full/im1.png --D 256 --Wb 16 --warmup 5 --iters 20
for k in 4 8; do
    for wb in 16 32; do
        ./build/sgm_gpu --version v2b --left data/motorcycle_full/im0.png --right data/motorcycle_full/im1.png --D 256 --K "$k" --Wb "$wb" --warmup 5 --iters 20
    done
done
