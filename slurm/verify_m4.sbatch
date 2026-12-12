#!/usr/bin/env bash
#SBATCH -p nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --mem=12G
#SBATCH -t 00:05:00
#SBATCH -J sgm_m4_verify
#SBATCH -o results/m4_verify_%j.out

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
    local scene="$1" left="$2" right="$3" disparities="$4" k="$5" wb="$6"
    echo "dataset=$scene version=v3 K=$k Wb=$wb"
    ./build/sgm_gpu --version v3 --left "data/$scene/$left" \
        --right "data/$scene/$right" --D "$disparities" --K "$k" --Wb "$wb" \
        --warmup 0 --iters 1 --verify
}

verify_scene() {
    verify "$@" 8 32
    verify "$@" 4 16
}

verify_scene cones im2.png im6.png 64
verify_scene teddy im2.png im6.png 64
verify_scene motorcycle_half im0.png im1.png 128
verify motorcycle_full im0.png im1.png 256 8 32

benchmark() {
    local scene="$1" disparities="$2" version
    echo "=== M4 QUICK BENCHMARK ($scene D=$disparities) ==="
    for version in v1b v2b v3; do
        local tile_args=()
        if [[ "$version" != v1b ]]; then
            tile_args=(--K 8 --Wb 32)
        fi
        ./build/sgm_gpu --version "$version" --left "data/$scene/im0.png" \
            --right "data/$scene/im1.png" --D "$disparities" \
            "${tile_args[@]}" --warmup 5 --iters 20
    done
}

benchmark motorcycle_half 128
benchmark motorcycle_full 256
