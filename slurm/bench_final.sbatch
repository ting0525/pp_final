#!/usr/bin/env bash
#SBATCH -p nvidia
#SBATCH --gres=gpu:nvidia:1
#SBATCH --mem=16G
#SBATCH -t 00:05:00
#SBATCH -J sgm_m6_bench
#SBATCH -o results/m6_bench_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"

if ! type module >/dev/null 2>&1 || ! module load cuda; then
    export PATH="/usr/local/cuda/bin:$PATH"
fi

nvidia-smi
echo "=== EMPTY LAUNCH ==="
./build/sgm_gpu --empty-launch

echo "=== VERIFY V1C (0-DIFF) ==="
./build/sgm_gpu --version v1c --left data/cones/im2.png --right data/cones/im6.png --D 64 --warmup 0 --iters 1 --verify
./build/sgm_gpu --version v1c --left data/teddy/im2.png --right data/teddy/im6.png --D 64 --warmup 0 --iters 1 --verify
./build/sgm_gpu --version v1c --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png --D 128 --warmup 0 --iters 1 --verify
./build/sgm_gpu --version v1c --left data/motorcycle_full/im0.png --right data/motorcycle_full/im1.png --D 256 --warmup 0 --iters 1 --verify

run_suite() {
    local scene="$1" left="$2" right="$3" D="$4" gt="$5" scale="$6"
    echo "=== ABLATION SUITE dataset=$scene D=$D ==="
    for ver in v1a v1b v1c v2a v2b v2c v3 v3c; do
        local extra=()
        if [[ "$ver" == "v2a" ]]; then extra=(--K 1 --Wb 4); fi
        if [[ "$ver" == "v2b" || "$ver" == "v3" ]]; then extra=(--K 8 --Wb 32); fi
        echo "--- dataset=$scene version=$ver ---"
        ./build/sgm_gpu --version "$ver" --left "data/$scene/$left" --right "data/$scene/$right" \
            --D "$D" "${extra[@]}" --warmup 5 --iters 20 --gt "data/$scene/$gt" --gt-scale "$scale"
    done
    echo "--- dataset=$scene version=libsgm ---"
    ./build/bench_libsgm --left "data/$scene/$left" --right "data/$scene/$right" \
        --D "$D" --paths 8 --warmup 5 --iters 20 --gt "data/$scene/$gt" --gt-scale "$scale"
}

run_suite cones im2.png im6.png 64 disp2.png 4
run_suite teddy im2.png im6.png 64 disp2.png 4
run_suite motorcycle_half im0.png im1.png 128 disp0.pfm 1
run_suite motorcycle_full im0.png im1.png 256 disp0.pfm 1

echo "=== V2B PARAMETER SWEEP (motorcycle_half D=128) ==="
for k in 1 2 4 8 16; do
    for wb in 4 8 9 16 32 64; do
        echo "--- sweep K=$k Wb=$wb ---"
        ./build/sgm_gpu --version v2b --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png \
            --D 128 --K "$k" --Wb "$wb" --warmup 5 --iters 20
    done
done

echo "=== 4-PATH VS 8-PATH TRADEOFF ==="
for paths in 4 8; do
    for ver in v1b v1c; do
        echo "--- tradeoff dataset=cones version=$ver paths=$paths ---"
        ./build/sgm_gpu --version "$ver" --left data/cones/im2.png --right data/cones/im6.png \
            --D 64 --paths "$paths" --warmup 5 --iters 20 --gt data/cones/disp2.png --gt-scale 4
        echo "--- tradeoff dataset=teddy version=$ver paths=$paths ---"
        ./build/sgm_gpu --version "$ver" --left data/teddy/im2.png --right data/teddy/im6.png \
            --D 64 --paths "$paths" --warmup 5 --iters 20 --gt data/teddy/disp2.png --gt-scale 4
        echo "--- tradeoff dataset=motorcycle_half version=$ver paths=$paths ---"
        ./build/sgm_gpu --version "$ver" --left data/motorcycle_half/im0.png --right data/motorcycle_half/im1.png \
            --D 128 --paths "$paths" --warmup 5 --iters 20 --gt data/motorcycle_half/disp0.pfm
    done
done
