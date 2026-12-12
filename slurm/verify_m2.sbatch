#!/usr/bin/env bash
#SBATCH -p nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH -t 00:05:00
#SBATCH -J sgm_m2_verify
#SBATCH -o results/m2_verify_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if ! type module >/dev/null 2>&1 || ! module load cuda; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

nvidia-smi
./build/sgm_gpu --empty-launch

verify() {
    local version="$1" scene="$2" left="$3" right="$4" disparities="$5"
    shift 5
    echo "dataset=$scene"
    ./build/sgm_gpu --version "$version" --left "data/$scene/$left" \
        --right "data/$scene/$right" --D "$disparities" --verify "$@"
}

for version in v1a v1b; do
    verify "$version" cones im2.png im6.png 64
    verify "$version" teddy im2.png im6.png 64
    verify "$version" motorcycle_half im0.png im1.png 128 --iters 20
done
verify v1b motorcycle_full im0.png im1.png 256 --iters 20
